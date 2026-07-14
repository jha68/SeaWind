from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


ROBUST_STD_PENALTY = 0.3


def robust_score(values: Iterable[float]) -> float:
    scores = np.asarray(list(values), dtype=float)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Robust score requires at least one finite value")
    return float(scores.mean() - ROBUST_STD_PENALTY * scores.std(ddof=0))


def aggregate_candidate_metrics(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    required = {"candidate", "target", "fold_id", "official_score"}
    missing = required - set(fold_metrics.columns)
    if missing:
        raise ValueError(f"Fold metrics missing columns: {sorted(missing)}")
    if fold_metrics.duplicated(["candidate", "target", "fold_id"]).any():
        raise ValueError("Fold metrics contain duplicate candidate/target/fold rows")
    values = pd.to_numeric(fold_metrics["official_score"], errors="coerce")
    if len(values) == 0 or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Fold metrics official_score must be finite")

    target_rows: list[dict[str, object]] = []
    for (candidate, target), part in fold_metrics.assign(official_score=values).groupby(
        ["candidate", "target"], sort=True
    ):
        scores = part["official_score"].to_numpy(dtype=float)
        target_rows.append(
            {
                "candidate": str(candidate),
                "target": str(target),
                "target_mean_score": float(scores.mean()),
                "target_robust": robust_score(scores),
            }
        )
    target_metrics = pd.DataFrame(target_rows)

    rows: list[dict[str, object]] = []
    normalized = fold_metrics.assign(official_score=values)
    for candidate, part in normalized.groupby("candidate", sort=True):
        target_part = target_metrics[target_metrics["candidate"].eq(str(candidate))]
        scores = part["official_score"].to_numpy(dtype=float)
        rows.append(
            {
                "candidate": str(candidate),
                "mean_score": float(scores.mean()),
                "target_balanced_robust": float(target_part["target_robust"].mean()),
                "pooled_robust": robust_score(scores),
                "worst_target_robust": float(target_part["target_robust"].min()),
                "target_count": int(len(target_part)),
                "fold_metric_count": int(len(part)),
            }
        )
    return pd.DataFrame(rows).sort_values("candidate").reset_index(drop=True)


def select_candidate(fold_metrics: pd.DataFrame) -> str:
    summary = aggregate_candidate_metrics(fold_metrics)
    ranked = summary.sort_values(
        [
            "target_balanced_robust",
            "worst_target_robust",
            "mean_score",
            "candidate",
        ],
        ascending=[False, False, False, True],
        kind="mergesort",
    )
    return str(ranked.iloc[0]["candidate"])
