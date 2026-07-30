from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from seawind_portfolio.context import join_for_evaluation
from seawind_portfolio.g3_discovery import (
    F1VariantEvidence,
    select_f1_survivor,
)
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.scoring import score_official


VARIANTS = ("B1", "B2", "B3", "B4")


def released_batch_record(
    sealed: dict[str, object],
    *,
    released_at: str,
) -> dict[str, object]:
    if sealed.get("batch_status") != "BATCH_SEALED":
        raise ValueError("only a sealed evaluation batch can release metrics")
    released = copy.deepcopy(sealed)
    released["batch_status"] = "METRICS_RELEASED"
    released["metrics_released_at"] = released_at
    return released


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Release G3 F1 metrics after the complete ablation batch seal."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--batch-contract", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--restricted-labels", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    return parser.parse_args()


def _g3_period(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    g3 = frame.loc[frame["target"].eq("kpx_group_3")].copy()
    g3["operational_day_id"] = (
        g3["forecast_kst_dtm"] - pd.Timedelta(hours=1)
    ).dt.strftime("%Y-%m-%d")
    days = sorted(g3["operational_day_id"].unique())
    screen_days = set(days[:30])
    return (
        g3.loc[g3["operational_day_id"].isin(screen_days)].copy(),
        g3.loc[~g3["operational_day_id"].isin(screen_days)].copy(),
    )


def _delta(candidate: object, parent: object) -> dict[str, float]:
    return {
        "total_delta": candidate.official_total - parent.official_total,
        "one_minus_nmae_delta": (
            candidate.official_one_minus_nmae
            - parent.official_one_minus_nmae
        ),
        "ficr_delta": candidate.official_ficr - parent.official_ficr,
    }


def main() -> None:
    args = parse_args()
    contract = json.loads(args.batch_contract.read_text(encoding="utf-8"))
    batch = contract["batch_record"]
    if batch["batch_status"] != "BATCH_SEALED":
        raise RuntimeError("G3 F1 metrics require a complete sealed batch")
    if len(batch["produced_artifact_ids"]) != 5:
        raise RuntimeError("G3 F1 batch does not contain all four variants and P0")
    for role, expected_hash in contract["artifact_hashes"].items():
        path = Path(contract["artifact_paths"][role])
        if file_sha256(path) != expected_hash:
            raise ValueError(f"sealed G3 F1 artifact hash changed: {role}")

    context = pd.read_parquet(args.authorized_context)
    labels = pd.read_parquet(args.restricted_labels)
    evaluated: dict[str, pd.DataFrame] = {}
    metrics: dict[str, dict[str, object]] = {}
    for role in (*VARIANTS, "P0"):
        prediction = pd.read_parquet(contract["artifact_paths"][role])
        evaluated[role] = join_for_evaluation(prediction, context, labels)
    parent_screen, parent_discovery = _g3_period(evaluated["P0"])
    parent_screen_metrics = score_official(parent_screen)
    parent_discovery_metrics = score_official(parent_discovery)
    parent_portfolio_metrics = score_official(evaluated["P0"])

    calibration_payload = json.loads(
        args.gate_calibration.read_text(encoding="utf-8")
    )
    if not calibration_payload.get("sealed", False):
        raise ValueError("G3 F1 evaluator requires sealed gate calibration")
    calibration = SimpleNamespace(**calibration_payload)
    evidence: list[F1VariantEvidence] = []
    for variant in VARIANTS:
        screen, discovery = _g3_period(evaluated[variant])
        screen_metrics = score_official(screen)
        discovery_metrics = score_official(discovery)
        portfolio_metrics = score_official(evaluated[variant])
        screen_delta = _delta(screen_metrics, parent_screen_metrics)
        discovery_delta = _delta(
            discovery_metrics,
            parent_discovery_metrics,
        )
        portfolio_delta = _delta(
            portfolio_metrics,
            parent_portfolio_metrics,
        )
        g3_prediction = pd.read_parquet(
            contract["artifact_paths"][variant]
        )
        correction = g3_prediction.loc[
            g3_prediction["target"].eq("kpx_group_3"),
            "effective_correction",
        ].to_numpy(dtype=np.float64)
        screen_pass = (
            screen_delta["total_delta"]
            >= -float(calibration.material_regression_limit)
        )
        evidence.append(
            F1VariantEvidence(
                variant=variant,
                stage_id="F1",
                total_delta=discovery_delta["total_delta"],
                ficr_delta=discovery_delta["ficr_delta"],
                mean_absolute_correction=float(np.mean(np.abs(correction))),
                integrity_pass=screen_pass,
            )
        )
        metrics[variant] = {
            "screen": {
                "candidate": asdict(screen_metrics),
                "parent": asdict(parent_screen_metrics),
                **screen_delta,
                "material_regression_guard_pass": screen_pass,
            },
            "discovery": {
                "candidate": asdict(discovery_metrics),
                "parent": asdict(parent_discovery_metrics),
                **discovery_delta,
            },
            "portfolio_diagnostic": {
                "candidate": asdict(portfolio_metrics),
                "parent": asdict(parent_portfolio_metrics),
                **portfolio_delta,
            },
            "mean_absolute_correction_mw": float(
                np.mean(np.abs(correction))
            ),
        }
    selection = select_f1_survivor(evidence, calibration)
    released_record = released_batch_record(
        batch,
        released_at=datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
    )
    released_path = (
        args.cycle_root / "g3" / "contracts" / "f1_batch_released.json"
    )
    atomic_write_json(
        released_path,
        {
            "batch_record": released_record,
            "sealed_batch_contract_sha256": file_sha256(
                args.batch_contract
            ),
        },
    )
    report = {
        "stage_id": "F1",
        "batch_id": batch["evaluation_batch_id"],
        "batch_status_before_release": batch["batch_status"],
        "screen_contract": "FIRST_30_COMPLETE_G3_OPERATIONAL_DAYS",
        "discovery_contract": "REMAINING_G3_F1_OPERATIONAL_DAYS",
        "metrics": metrics,
        "selection": asdict(selection),
        "minimum_material_gain": float(calibration.minimum_material_gain),
        "material_regression_limit": float(
            calibration.material_regression_limit
        ),
        "artifact_hashes": contract["artifact_hashes"],
        "authorized_context_sha256": file_sha256(args.authorized_context),
        "restricted_labels_sha256": file_sha256(args.restricted_labels),
        "batch_contract_sha256": file_sha256(args.batch_contract),
        "released_batch_record_sha256": file_sha256(released_path),
        "metrics_released": True,
    }
    output = (
        args.cycle_root / "metrics" / "released" / "g3_f1_discovery.json"
    )
    atomic_write_json(output, report)
    if selection.variant is not None:
        policy = {
            "candidate_policy_id": "P2_candidate",
            "hypothesis_id": "T1_G3_SEMANTIC_ADAPTER",
            "lineage_id": "EXP140_INSPIRED_SEMANTIC_G3_ADAPTER",
            "variant": selection.variant,
            "target_scope": ["kpx_group_3"],
            "parent_policy_id": contract["frozen_parent_policy_id"],
            "source_metric_artifact_sha256": file_sha256(output),
            "status": selection.status,
        }
        atomic_write_json(
            args.cycle_root
            / "g3"
            / "contracts"
            / "f1_selection_contract.json",
            policy,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
