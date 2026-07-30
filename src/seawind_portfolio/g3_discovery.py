"""F1-only walk-forward discovery for the semantic G3 adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .g3_bayesian import (
    EMBEDDING_COLUMNS,
    fit_bayesian_variant,
)
from .g3_contract import G3AdapterConfig
from .predictions import build_additive_prediction


@dataclass(frozen=True)
class F1VariantEvidence:
    variant: str
    stage_id: str
    total_delta: float
    ficr_delta: float
    mean_absolute_correction: float
    integrity_pass: bool


@dataclass(frozen=True)
class F1SurvivorSelection:
    status: str
    variant: str | None
    reason: str
    eligible_variants: tuple[str, ...]


def build_authorized_g3_adapter_labels(
    evaluation_labels: pd.DataFrame,
    inference_context: pd.DataFrame,
) -> pd.DataFrame:
    key = (
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
    )
    label_required = {*key, "actual", "is_official"}
    context_required = {*key, "capacity"}
    missing_label = sorted(label_required - set(evaluation_labels.columns))
    missing_context = sorted(context_required - set(inference_context.columns))
    if missing_label or missing_context:
        raise ValueError(
            "G3 adapter label inputs are incomplete: "
            f"labels={missing_label}, context={missing_context}"
        )
    labels = evaluation_labels.loc[
        evaluation_labels["target"].eq("kpx_group_3")
        & evaluation_labels["fold_id"].eq("G3-F1"),
        [*key, "actual"],
    ].copy()
    context = inference_context.loc[
        inference_context["target"].eq("kpx_group_3")
        & inference_context["fold_id"].eq("G3-F1"),
        [*key, "capacity"],
    ].copy()
    if labels.duplicated(list(key)).any() or context.duplicated(list(key)).any():
        raise ValueError("G3 adapter label input has duplicate key")
    joined = labels.merge(
        context,
        on=list(key),
        how="inner",
        validate="one_to_one",
    )
    if len(joined) != len(labels) or len(joined) != len(context):
        raise ValueError("G3 adapter label/context key parity failed")
    numeric = joined.loc[:, ["actual", "capacity"]].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(numeric).all()
        or np.any(joined["capacity"].to_numpy(dtype=np.float64) <= 0.0)
    ):
        raise ValueError("G3 adapter label/context values are invalid")
    joined["actual_cf"] = joined["actual"] / joined["capacity"]
    return joined.loc[:, [*key, "actual_cf"]].sort_values(
        list(key),
        kind="mergesort",
        ignore_index=True,
    )


def _join_parent_and_encoding(
    parent_state: pd.DataFrame,
    encoded: pd.DataFrame,
) -> pd.DataFrame:
    parent_required = {
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "parent_cf",
        "actual_cf",
    }
    encoded_required = {
        "target",
        "forecast_kst_dtm",
        "source_eligible",
        "source_head_cf",
        *EMBEDDING_COLUMNS,
    }
    missing_parent = sorted(parent_required - set(parent_state.columns))
    missing_encoded = sorted(encoded_required - set(encoded.columns))
    if missing_parent or missing_encoded:
        raise ValueError(
            "G3 discovery missing state columns: "
            f"parent={missing_parent}, encoded={missing_encoded}"
        )
    parent = parent_state.copy()
    source = encoded.copy()
    key = ["target", "forecast_kst_dtm"]
    if parent.duplicated(key).any() or source.duplicated(key).any():
        raise ValueError("G3 discovery has duplicate row key")
    parent_key = set(map(tuple, parent.loc[:, key].itertuples(index=False)))
    source_key = set(map(tuple, source.loc[:, key].itertuples(index=False)))
    if parent_key != source_key:
        raise ValueError("G3 parent and encoded key sets differ")
    joined = parent.merge(source, on=key, how="inner", validate="one_to_one")
    joined["forecast_kst_dtm"] = pd.to_datetime(
        joined["forecast_kst_dtm"], errors="raise"
    )
    if joined["forecast_kst_dtm"].dt.tz is None:
        raise ValueError("G3 discovery timestamps must be timezone-aware")
    numeric_columns = (
        "parent_cf",
        "actual_cf",
        "source_head_cf",
        *EMBEDDING_COLUMNS,
    )
    if not np.isfinite(
        joined.loc[:, numeric_columns].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("G3 discovery state is non-finite")
    if not joined["source_eligible"].astype(bool).all():
        raise ValueError("G3 discovery contains ineligible source encoding")
    joined["operational_day_id"] = (
        joined["forecast_kst_dtm"] - pd.Timedelta(hours=1)
    ).dt.strftime("%Y-%m-%d")
    return joined.sort_values(
        ["forecast_kst_dtm", "target"],
        kind="mergesort",
        ignore_index=True,
    )


def run_g3_f1_walk_forward(
    parent_state: pd.DataFrame,
    encoded: pd.DataFrame,
    config: G3AdapterConfig,
    *,
    variants: Sequence[str],
    capacity: float,
) -> tuple[Mapping[str, pd.DataFrame], Mapping[str, pd.DataFrame]]:
    """Fit each F1 ablation only on G3 rows earlier than the current day."""

    if len(set(variants)) != len(tuple(variants)) or not variants:
        raise ValueError("G3 F1 variants must be unique and non-empty")
    if not np.isfinite(capacity) or capacity <= 0.0:
        raise ValueError("G3 capacity must be finite and positive")
    rows = _join_parent_and_encoding(parent_state, encoded)
    prediction_parts: dict[str, list[pd.DataFrame]] = {
        variant: [] for variant in variants
    }
    diagnostic_parts: dict[str, list[dict[str, object]]] = {
        variant: [] for variant in variants
    }
    for operational_day_id, validation in rows.groupby(
        "operational_day_id",
        sort=True,
    ):
        validation = validation.sort_values("forecast_kst_dtm")
        validation_start = validation["forecast_kst_dtm"].min()
        history = rows.loc[
            rows["forecast_kst_dtm"] < validation_start
        ].copy()
        for variant in variants:
            fit = fit_bayesian_variant(
                variant,
                history,
                validation,
                config,
            )
            anchor = validation["parent_cf"].to_numpy(dtype=np.float64) * capacity
            raw = fit.raw_correction * capacity
            bounded = fit.bounded_correction * capacity
            request = pd.DataFrame(
                {
                    "protocol_id": "nested",
                    "target": validation["target"].astype(str).to_numpy(),
                    "fold_id": validation["fold_id"].astype(str).to_numpy(),
                    "forecast_kst_dtm": validation[
                        "forecast_kst_dtm"
                    ].to_numpy(),
                    "anchor_prediction": anchor,
                    "raw_correction": raw,
                    "bounded_correction": bounded,
                    "capacity": capacity,
                }
            )
            prediction = build_additive_prediction(request)
            prediction["fallback_reason"] = fit.fallback_reason
            prediction["reliability"] = fit.reliability
            prediction_parts[variant].append(prediction)
            diagnostic_parts[variant].append(
                {
                    "variant": variant,
                    "operational_day_id": str(operational_day_id),
                    "validation_start": validation_start.isoformat(),
                    "validation_row_count": int(len(validation)),
                    "source_row_count": fit.source_row_count,
                    "minimum_source_rows": fit.minimum_source_rows,
                    "fold_included": fit.fold_included,
                    "fallback_reason": fit.fallback_reason,
                    "zero_variance_columns": list(
                        fit.zero_variance_columns
                    ),
                    "noise_variance": fit.noise_variance,
                    "mean_epistemic_variance": float(
                        np.mean(fit.epistemic_variance)
                    ),
                    "mean_reliability": float(np.mean(fit.reliability)),
                    "mean_absolute_correction": float(
                        np.mean(np.abs(fit.bounded_correction))
                    ),
                }
            )
    predictions = {
        variant: pd.concat(parts, ignore_index=True).sort_values(
            ["forecast_kst_dtm", "target"],
            kind="mergesort",
            ignore_index=True,
        )
        for variant, parts in prediction_parts.items()
    }
    diagnostics = {
        variant: pd.DataFrame(parts)
        for variant, parts in diagnostic_parts.items()
    }
    return predictions, diagnostics


def select_f1_survivor(
    evidence: Sequence[F1VariantEvidence],
    calibration: object,
) -> F1SurvivorSelection:
    if not evidence:
        raise ValueError("F1 survivor selection requires evidence")
    if any(item.stage_id != "F1" for item in evidence):
        raise ValueError("G3 survivor selector accepts F1 evidence only")
    variants = [item.variant for item in evidence]
    if len(variants) != len(set(variants)):
        raise ValueError("duplicate F1 variant evidence")
    frozen_order = {"B1": 0, "B2": 1, "B3": 2, "B4": 3}
    if not set(variants).issubset(frozen_order):
        raise ValueError("unknown F1 Bayesian variant")
    minimum_gain = float(calibration.minimum_material_gain)
    eligible = [
        item
        for item in evidence
        if item.integrity_pass and item.total_delta >= minimum_gain
    ]
    if not eligible:
        return F1SurvivorSelection(
            status="NOT_ELIGIBLE",
            variant=None,
            reason="NO_VARIANT_PASSED_F1_MATERIAL_GATE",
            eligible_variants=(),
        )
    best_total = max(item.total_delta for item in eligible)
    equivalent = [
        item
        for item in eligible
        if best_total - item.total_delta < minimum_gain
    ]
    selected = sorted(
        equivalent,
        key=lambda item: (
            -item.ficr_delta,
            frozen_order[item.variant],
            item.mean_absolute_correction,
        ),
    )[0]
    return F1SurvivorSelection(
        status="CONSTRUCTION_CANDIDATE",
        variant=selected.variant,
        reason="F1_MATERIAL_GATE_AND_FROZEN_TIE_BREAK",
        eligible_variants=tuple(
            item.variant
            for item in sorted(
                eligible,
                key=lambda item: frozen_order[item.variant],
            )
        ),
    )
