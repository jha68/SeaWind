from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from metrics_gbdt_v5 import FROZEN_V5_CONSTANTS, apply_capped_correction, ficr_class
from regime_context_gbdt_v5 import validate_inference_columns
from validation_gbdt_v2 import CAPACITY_KWH


WINTER_BLOCKS = {
    "winter_2022_23": ("2022-12-01", "2023-03-01"),
    "winter_2023_24": ("2023-12-01", "2024-03-01"),
    "winter_2024_25": ("2024-12-01", "2025-03-01"),
}
SHARED_BLOCKS = {
    "S1": ("2023-07-01", "2024-01-01"),
    "S2": ("2024-01-01", "2024-07-01"),
    "S3": ("2024-07-01", "2025-01-01"),
}


@dataclass
class FittedDetector:
    model: Any
    feature_columns: tuple[str, ...]
    descriptive: bool
    operational_gate_authorized: bool
    threshold: float = 0.5

    def _features(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns).difference(frame.columns)
        if missing:
            raise ValueError(f"Detector inference is missing features: {sorted(missing)}")
        validate_inference_columns(self.feature_columns)
        return frame.loc[:, self.feature_columns]

    def predict_probability(self, frame: pd.DataFrame) -> np.ndarray:
        probabilities = self.model.predict_proba(self._features(frame))
        classes = list(self.model.classes_)
        if True in classes:
            return probabilities[:, classes.index(True)]
        if 1 in classes:
            return probabilities[:, classes.index(1)]
        return np.zeros(len(frame), dtype=float)

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.descriptive:
            probability = self.predict_probability(frame)
            return pd.DataFrame({"probability": probability}, index=frame.index)
        probabilities = self.model.predict_proba(self._features(frame))
        classes = list(self.model.classes_)
        result = pd.DataFrame(index=frame.index)
        for output, settlement_class in (("p4", 4), ("p3", 3), ("p0", 0)):
            result[output] = probabilities[:, classes.index(settlement_class)] if settlement_class in classes else 0.0
        result["expected_ficr_loss"] = result["p3"] + 4.0 * result["p0"]
        return result


def _model(label: pd.Series, *, multiclass: bool = False) -> Any:
    unique = pd.Series(label).dropna().unique()
    if len(unique) < 2:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyClassifier(strategy="prior")),
            ]
        )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2_000, random_state=42, class_weight="balanced")),
        ]
    )


def _fit_model(frame: pd.DataFrame, label: pd.Series, features: Sequence[str], *, multiclass: bool) -> Any:
    validate_inference_columns(features)
    model = _model(label, multiclass=multiclass)
    model.fit(frame.loc[:, list(features)], pd.Series(label, index=frame.index))
    return model


def _rates(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    capacities = frame["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    actual = frame["actual"].to_numpy(dtype=float)
    prediction = frame["prediction"].to_numpy(dtype=float)
    signed = (prediction - actual) / capacities
    return signed, np.abs(signed), capacities


def fit_boundary_multiclass_descriptive(
    outer_train: pd.DataFrame,
    feature_columns: Sequence[str],
) -> FittedDetector:
    _, absolute, _ = _rates(outer_train)
    label = pd.Series(ficr_class(absolute), index=outer_train.index)
    model = _fit_model(outer_train, label, feature_columns, multiclass=True)
    return FittedDetector(model, tuple(feature_columns), descriptive=True, operational_gate_authorized=False)


def make_recoverable_failure_label(
    frame: pd.DataFrame,
    cap_fraction: float,
    direction: Literal["over", "under"],
) -> pd.Series:
    if direction not in {"over", "under"}:
        raise ValueError(f"Unknown direction: {direction}")
    signed, absolute, _ = _rates(frame)
    before = ficr_class(absolute)
    after = np.zeros(len(frame), dtype=int)
    for target, index in frame.groupby("target", sort=False).groups.items():
        rows = frame.loc[index]
        corrected, _ = apply_capped_correction(
            str(target),
            rows["prediction"].to_numpy(dtype=float),
            rows["actual"].to_numpy(dtype=float) - rows["prediction"].to_numpy(dtype=float),
            cap_fraction,
        )
        capacity = float(CAPACITY_KWH[str(target)])
        after[list(frame.index.get_indexer(index))] = ficr_class(
            np.abs(corrected - rows["actual"].to_numpy(dtype=float)) / capacity
        )
    direction_mask = signed > 0 if direction == "over" else signed < 0
    return pd.Series(direction_mask & (after > before), index=frame.index, dtype=bool)


def make_shared_state_label(frame: pd.DataFrame, block: str) -> pd.Series:
    if block not in SHARED_BLOCKS:
        raise ValueError(f"Unknown shared block: {block}")
    working = frame.copy()
    if "block" in working:
        in_block = working["block"].eq(block)
    else:
        timestamp = pd.to_datetime(working["forecast_kst_dtm"])
        start, end = SHARED_BLOCKS[block]
        in_block = timestamp.ge(start) & timestamp.lt(end)
    signed, _, capacities = _rates(working)
    working["is_official"] = working["actual"].to_numpy(dtype=float) >= 0.10 * capacities
    working["large_positive"] = signed > 0.08
    working["in_block"] = in_block.to_numpy()
    positive_timestamps: set[pd.Timestamp] = set()
    for timestamp, group in working.loc[working["in_block"]].groupby("forecast_kst_dtm", sort=False):
        official = group.loc[group["is_official"]]
        same_role = "outer_role" not in official or official["outer_role"].nunique(dropna=False) == 1
        if len(official) >= 2 and official["target"].nunique() >= 2 and official["large_positive"].sum() >= 2 and same_role:
            positive_timestamps.add(pd.Timestamp(timestamp))
    timestamps = pd.to_datetime(working["forecast_kst_dtm"])
    return pd.Series(in_block.to_numpy() & timestamps.isin(positive_timestamps), index=frame.index, dtype=bool)


def make_g3_sign_label(frame: pd.DataFrame) -> pd.Series:
    if not frame["target"].eq("kpx_group_3").all():
        raise ValueError("G3 sign label accepts kpx_group_3 rows only")
    signed, _, _ = _rates(frame)
    threshold = float(FROZEN_V5_CONSTANTS["g3_near_zero_threshold"])
    epsilon = 1e-12
    values = np.select(
        [signed < -threshold - epsilon, signed > threshold + epsilon],
        ["underprediction", "overprediction"],
        default="near_zero",
    )
    return pd.Series(values, index=frame.index)


def fit_operational_detector(
    outer_train: pd.DataFrame,
    label: pd.Series,
    feature_columns: Sequence[str],
) -> FittedDetector:
    model = _fit_model(outer_train, pd.Series(label, index=outer_train.index).astype(bool), feature_columns, multiclass=False)
    return FittedDetector(model, tuple(feature_columns), descriptive=False, operational_gate_authorized=True)


def _recoverable_values(
    frame: pd.DataFrame,
    cap_fraction: float,
    direction: str,
) -> tuple[pd.Series, pd.Series]:
    label = make_recoverable_failure_label(frame, cap_fraction, direction)
    signed, absolute, _ = _rates(frame)
    before = ficr_class(absolute)
    values = np.zeros(len(frame), dtype=float)
    for target, index in frame.groupby("target", sort=False).groups.items():
        rows = frame.loc[index]
        corrected, _ = apply_capped_correction(
            str(target),
            rows["prediction"].to_numpy(dtype=float),
            rows["actual"].to_numpy(dtype=float) - rows["prediction"].to_numpy(dtype=float),
            cap_fraction,
        )
        after = ficr_class(
            np.abs(corrected - rows["actual"].to_numpy(dtype=float)) / float(CAPACITY_KWH[str(target)])
        )
        positions = frame.index.get_indexer(index)
        values[positions] = rows["actual"].to_numpy(dtype=float) * (after - before[positions])
    return label, pd.Series(values, index=frame.index)


def score_operating_points(
    detector: FittedDetector,
    outer_valid: pd.DataFrame,
    cap_fraction: float,
    direction: str,
    budgets: tuple[float, ...] = (0.05, 0.10),
) -> pd.DataFrame:
    label, recoverable_value = _recoverable_values(outer_valid, cap_fraction, direction)
    scores = detector.predict_probability(outer_valid)
    prevalence = float(label.mean()) if len(label) else 0.0
    if label.nunique() >= 2:
        roc_auc = float(roc_auc_score(label, scores))
        pr_auc = float(average_precision_score(label, scores))
    else:
        roc_auc = float("nan")
        pr_auc = prevalence
    pr_lift = pr_auc / prevalence if prevalence > 0 else float("nan")
    denominator = float(recoverable_value.clip(lower=0).sum())
    order = np.argsort(-scores, kind="stable")
    rows: list[dict[str, object]] = []
    for budget in budgets:
        take = max(1, int(np.ceil(len(outer_valid) * budget))) if len(outer_valid) else 0
        selected_positions = order[:take]
        selected_label = label.to_numpy()[selected_positions] if take else np.asarray([], dtype=bool)
        selected_value = recoverable_value.to_numpy()[selected_positions] if take else np.asarray([], dtype=float)
        precision = float(selected_label.mean()) if take else float("nan")
        rows.append(
            {
                "cap_fraction": float(cap_fraction),
                "direction": direction,
                "coverage_budget": float(budget),
                "rows": int(len(outer_valid)),
                "positive_rows": int(label.sum()),
                "prevalence": prevalence,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "pr_auc_lift": pr_lift,
                "precision_at_budget": precision,
                "precision_lift": precision / prevalence if prevalence > 0 else float("nan"),
                "recall_at_budget": float(selected_label.sum() / label.sum()) if label.sum() else 0.0,
                "recoverable_loss_denominator": denominator,
                "recoverable_ficr_loss_capture": float(np.clip(selected_value, 0, None).sum() / denominator) if denominator else 0.0,
                "operating_threshold": float(scores[selected_positions[-1]]) if take else 1.0,
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GBDT V5 regime detectability")
    parser.add_argument("--analysis-run-id", default="gbdt_official_ficr_diagnostics_v5")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/analysis_runs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise SystemExit(
        "Phase 2 aggregate CLI is enabled after event/transfer primitives are installed; "
        f"analysis={args.analysis_run_id}, output={args.output_dir}"
    )


if __name__ == "__main__":
    main()
