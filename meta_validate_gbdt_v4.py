from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from itertools import product
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from selection_gbdt_v4 import aggregate_candidate_metrics, robust_score, select_candidate
from validation_gbdt_v3 import CAPACITY_KWH, official_group_metrics


KEY_COLUMNS = ["target", "fold_id", "forecast_kst_dtm"]
PREDICTION_COLUMNS = [*KEY_COLUMNS, "actual", "prediction"]
DECISION_TYPES = {
    "alpha_selection",
    "target_source_selection",
    "ensemble_weight_selection",
}


@dataclass(frozen=True)
class CandidateArtifact:
    candidate_id: str
    predictions: pd.DataFrame
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class MetaValidationResult:
    decision_type: str
    selection_trace: pd.DataFrame
    heldout_metrics: pd.DataFrame
    summary: Mapping[str, Any]


def _fold_slot(value: str) -> str:
    match = re.search(r"(?:^|-)F(\d+)$", str(value))
    if match is None:
        raise ValueError(f"Fold id does not end in a temporal F-slot: {value}")
    return f"F{int(match.group(1))}"


def _normalized_predictions(artifact: CandidateArtifact) -> pd.DataFrame:
    missing = set(PREDICTION_COLUMNS) - set(artifact.predictions.columns)
    if missing:
        raise ValueError(f"{artifact.candidate_id}: OOF predictions missing columns {sorted(missing)}")
    frame = artifact.predictions.loc[:, PREDICTION_COLUMNS].copy()
    frame["target"] = frame["target"].astype(str)
    frame["fold_id"] = frame["fold_id"].astype(str)
    frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
    frame["actual"] = pd.to_numeric(frame["actual"], errors="coerce")
    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="coerce")
    if frame.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"{artifact.candidate_id}: duplicate OOF keys")
    if not np.isfinite(frame[["actual", "prediction"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{artifact.candidate_id}: non-finite OOF values")
    frame["fold_slot"] = frame["fold_id"].map(_fold_slot)
    return frame.sort_values(KEY_COLUMNS).reset_index(drop=True)


def _aligned_candidates(
    candidates: Sequence[CandidateArtifact],
    anchor: CandidateArtifact,
) -> tuple[dict[str, pd.DataFrame], str]:
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("Candidate ids must be unique")
    if anchor.candidate_id not in by_id:
        by_id[anchor.candidate_id] = anchor
    normalized = {candidate_id: _normalized_predictions(item) for candidate_id, item in by_id.items()}
    reference = normalized[anchor.candidate_id]
    reference_keys = reference[KEY_COLUMNS]
    reference_actual = reference["actual"].to_numpy(dtype=float)
    for candidate_id, frame in normalized.items():
        if not frame[KEY_COLUMNS].equals(reference_keys):
            raise ValueError(f"{candidate_id}: OOF keys do not align with anchor")
        if not np.allclose(frame["actual"].to_numpy(dtype=float), reference_actual, rtol=0.0, atol=1e-9):
            raise ValueError(f"{candidate_id}: OOF actual values do not align with anchor")
    return normalized, anchor.candidate_id


def _key_sha256(frame: pd.DataFrame) -> str:
    keys = frame.loc[:, KEY_COLUMNS].copy()
    keys["forecast_kst_dtm"] = keys["forecast_kst_dtm"].dt.strftime("%Y-%m-%d %H:%M:%S")
    encoded = json.dumps(keys.to_dict(orient="records"), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _fold_metrics(candidate_id: str, frame: pd.DataFrame, prediction: np.ndarray | None = None) -> pd.DataFrame:
    if prediction is not None:
        frame = frame.copy()
        frame["prediction"] = np.asarray(prediction, dtype=float)
    rows: list[dict[str, Any]] = []
    for (target, fold_id), part in frame.groupby(["target", "fold_id"], sort=True):
        metrics = official_group_metrics(
            str(target),
            part["actual"].to_numpy(dtype=float),
            part["prediction"].to_numpy(dtype=float),
        )
        score = metrics["official_score"]
        if score is None or not np.isfinite(score):
            raise ValueError(f"{candidate_id}/{target}/{fold_id}: official score is unavailable")
        rows.append(
            {
                "candidate": candidate_id,
                "target": str(target),
                "fold_id": str(fold_id),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def _simplex_weights(count: int, step: float) -> list[tuple[float, ...]]:
    if count < 1 or not 0 < step <= 1:
        raise ValueError("Ensemble grid requires candidates and 0 < step <= 1")
    units = int(round(1.0 / step))
    if not np.isclose(units * step, 1.0):
        raise ValueError("ensemble_step must divide 1 exactly")
    return [
        tuple(value / units for value in values)
        for values in product(range(units + 1), repeat=count)
        if sum(values) == units
    ]


def _weights_respect_caps(
    weights: tuple[float, ...],
    candidates: Sequence[CandidateArtifact],
    family_caps: Mapping[str, float],
) -> bool:
    totals: dict[str, float] = {}
    for weight, candidate in zip(weights, candidates, strict=True):
        family = str(candidate.metadata.get("family", candidate.candidate_id))
        totals[family] = totals.get(family, 0.0) + weight
    return all(total <= float(family_caps.get(family, 1.0)) + 1e-12 for family, total in totals.items())


def _blend_prediction(
    frames: Mapping[str, pd.DataFrame],
    candidates: Sequence[CandidateArtifact],
    weights: tuple[float, ...],
    mask: pd.Series,
) -> np.ndarray:
    matrix = np.column_stack(
        [frames[candidate.candidate_id].loc[mask, "prediction"].to_numpy(dtype=float) for candidate in candidates]
    )
    blended = matrix @ np.asarray(weights, dtype=float)
    targets = frames[candidates[0].candidate_id].loc[mask, "target"].to_numpy(dtype=str)
    for target in np.unique(targets):
        target_mask = targets == target
        blended[target_mask] = np.clip(blended[target_mask], 0.0, CAPACITY_KWH[target])
    return blended


def _select_ensemble_weights(
    frames: Mapping[str, pd.DataFrame],
    candidates: Sequence[CandidateArtifact],
    selection_mask: pd.Series,
    step: float,
    family_caps: Mapping[str, float],
) -> tuple[float, ...]:
    reference = frames[candidates[0].candidate_id].loc[selection_mask].copy()
    ranked: list[tuple[float, float, float, tuple[float, ...]]] = []
    for weights in _simplex_weights(len(candidates), step):
        if not _weights_respect_caps(weights, candidates, family_caps):
            continue
        prediction = _blend_prediction(frames, candidates, weights, selection_mask)
        summary = aggregate_candidate_metrics(_fold_metrics("__ensemble__", reference, prediction)).iloc[0]
        ranked.append(
            (
                -float(summary["target_balanced_robust"]),
                -float(summary["worst_target_robust"]),
                -float(summary["mean_score"]),
                weights,
            )
        )
    if not ranked:
        raise ValueError("No ensemble weights satisfy the configured family caps")
    return min(ranked)[3]


def _heldout_rows(
    selected_id: str,
    selected_frame: pd.DataFrame,
    anchor_id: str,
    anchor_frame: pd.DataFrame,
    heldout_slot: str,
) -> list[dict[str, Any]]:
    selected_metrics = _fold_metrics(selected_id, selected_frame)
    anchor_metrics = _fold_metrics(anchor_id, anchor_frame)
    rows: list[dict[str, Any]] = []
    for selected in selected_metrics.to_dict(orient="records"):
        anchor = anchor_metrics.loc[
            anchor_metrics["target"].eq(selected["target"])
            & anchor_metrics["fold_id"].eq(selected["fold_id"])
        ].iloc[0]
        rows.append(
            {
                "heldout_slot": heldout_slot,
                "target": selected["target"],
                "fold_id": selected["fold_id"],
                "selected_candidate": selected_id,
                "official_score": float(selected["official_score"]),
                "anchor_score": float(anchor["official_score"]),
                "delta": float(selected["official_score"] - anchor["official_score"]),
                "official_one_minus_nmae": float(selected["official_one_minus_nmae"]),
                "official_ficr": float(selected["official_ficr"]),
            }
        )
    return rows


def run_meta_validation(
    decision_type: str,
    candidates: list[CandidateArtifact],
    anchor: CandidateArtifact,
    fold_ids: tuple[str, ...] = ("F1", "F2", "F3"),
    *,
    ensemble_step: float = 0.10,
    family_caps: Mapping[str, float] | None = None,
) -> MetaValidationResult:
    if decision_type not in DECISION_TYPES:
        raise ValueError(f"Unknown decision_type: {decision_type}")
    if not candidates:
        raise ValueError("Meta-validation requires at least one candidate")
    frames, anchor_id = _aligned_candidates(candidates, anchor)
    ordered_candidates = sorted(candidates, key=lambda item: item.candidate_id)
    reference = frames[anchor_id]
    available_slots = set(reference["fold_slot"])
    missing_slots = set(fold_ids) - available_slots
    if missing_slots:
        raise ValueError(f"OOF predictions missing fold slots: {sorted(missing_slots)}")
    caps = dict(family_caps or {})
    trace_rows: list[dict[str, Any]] = []
    heldout_rows: list[dict[str, Any]] = []

    for heldout_slot in fold_ids:
        selection_slots = tuple(slot for slot in fold_ids if slot != heldout_slot)
        selection_mask = reference["fold_slot"].isin(selection_slots)
        heldout_mask = reference["fold_slot"].eq(heldout_slot)
        if decision_type == "ensemble_weight_selection":
            weights = _select_ensemble_weights(
                frames,
                ordered_candidates,
                selection_mask,
                ensemble_step,
                caps,
            )
            selected_id = "__ensemble__"
            selected_weights = {
                candidate.candidate_id: float(weight)
                for candidate, weight in zip(ordered_candidates, weights, strict=True)
            }
            heldout_reference = reference.loc[heldout_mask].copy()
            heldout_prediction = _blend_prediction(frames, ordered_candidates, weights, heldout_mask)
            heldout_selected = heldout_reference.assign(prediction=heldout_prediction)
        else:
            selection_metrics = pd.concat(
                [
                    _fold_metrics(candidate.candidate_id, frames[candidate.candidate_id].loc[selection_mask])
                    for candidate in ordered_candidates
                ],
                ignore_index=True,
            )
            selected_id = select_candidate(selection_metrics)
            selected_weights = None
            heldout_selected = frames[selected_id].loc[heldout_mask].copy()
        heldout_anchor = frames[anchor_id].loc[heldout_mask].copy()
        heldout_rows.extend(
            _heldout_rows(
                selected_id,
                heldout_selected,
                anchor_id,
                heldout_anchor,
                heldout_slot,
            )
        )
        trace_rows.append(
            {
                "heldout_slot": heldout_slot,
                "selection_slots": ",".join(selection_slots),
                "selection_rows": int(selection_mask.sum()),
                "heldout_rows": int(heldout_mask.sum()),
                "heldout_rows_in_selection": int((selection_mask & heldout_mask).sum()),
                "selection_key_sha256": _key_sha256(reference.loc[selection_mask]),
                "heldout_key_sha256": _key_sha256(reference.loc[heldout_mask]),
                "selected_candidate": selected_id,
                "selected_weights": selected_weights,
            }
        )

    heldout = pd.DataFrame(heldout_rows).sort_values(["heldout_slot", "target"]).reset_index(drop=True)
    meta_fold_metrics = heldout.rename(columns={"heldout_slot": "fold_id"}).assign(candidate="__meta_selection__")
    aggregate = aggregate_candidate_metrics(
        meta_fold_metrics[["candidate", "target", "fold_id", "official_score"]]
    ).iloc[0]
    anchor_fold_metrics = heldout[["target", "heldout_slot", "anchor_score"]].rename(
        columns={"heldout_slot": "fold_id", "anchor_score": "official_score"}
    ).assign(candidate=anchor_id)
    anchor_aggregate = aggregate_candidate_metrics(
        anchor_fold_metrics[["candidate", "target", "fold_id", "official_score"]]
    ).iloc[0]
    target_robust_deltas = [
        robust_score(part["official_score"].to_numpy(dtype=float))
        - robust_score(part["anchor_score"].to_numpy(dtype=float))
        for _, part in heldout.groupby("target", sort=True)
    ]
    temporal_deltas = heldout.groupby("heldout_slot", sort=True)["delta"].mean()
    summary = {
        "decision_type": decision_type,
        "meta_target_balanced_robust": float(aggregate["target_balanced_robust"]),
        "meta_target_balanced_robust_delta": float(
            aggregate["target_balanced_robust"] - anchor_aggregate["target_balanced_robust"]
        ),
        "meta_mean_score": float(aggregate["mean_score"]),
        "meta_mean_score_delta": float(aggregate["mean_score"] - anchor_aggregate["mean_score"]),
        "meta_pooled_robust": float(aggregate["pooled_robust"]),
        "meta_pooled_robust_delta": float(aggregate["pooled_robust"] - anchor_aggregate["pooled_robust"]),
        "worst_target_meta_robust": float(aggregate["worst_target_robust"]),
        "worst_target_meta_robust_delta": float(min(target_robust_deltas)),
        "positive_heldout_temporal_folds": int((temporal_deltas > 0).sum()),
        "mean_anchor_delta": float(heldout["delta"].mean()),
    }
    return MetaValidationResult(
        decision_type=decision_type,
        selection_trace=pd.DataFrame(trace_rows),
        heldout_metrics=heldout,
        summary=summary,
    )
